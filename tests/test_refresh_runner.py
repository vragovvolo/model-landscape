"""Unit tests for refresh_runner orchestration logic.

Tests the target selection, cadence scheduling, retry handling, and
result aggregation — the orchestration heart of the refresh system.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import pytest

from model_landscape.config import settings
from model_landscape.domain.models import (
    BaselinePolicy,
    InferenceContract,
    MonitorConfig,
    MonitorRuntimeState,
    RefreshResult,
)
from model_landscape.services import refresh_runner as refresh_runner_module
from model_landscape.services.refresh_runner import (
    MonitorRefreshResult,
    RefreshBatchResult,
    RefreshCounts,
    _bootstrap_range,
    _coerce_timestamp,
    _drift_cadence_delta,
    _failed_recently,
    _failure_backoff_minutes,
    _is_due,
    _performance_cadence_delta,
    _performance_repair_days,
    _reconcile_stale_running_runs,
    _schedule_state_after_failure,
    _schedule_state_after_success,
    run_refresh_cycle,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(
    model_key: str = "test_model",
    drift_cadence: str = "daily",
    performance_cadence: str = "disabled",
    baseline_n_days: int = 7,
) -> MonitorConfig:
    return MonitorConfig(
        model_key=model_key,
        display_name=model_key,
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
        ),
        baseline=BaselinePolicy(kind="rolling", n_days=baseline_n_days),
        drift_cadence_preset=drift_cadence,
        performance_cadence_preset=performance_cadence,
    )


def _make_state(
    model_key: str = "test_model",
    bootstrap_status: str = "completed",
    last_drift_refresh_at: str | None = None,
    next_drift_due_at: str | None = None,
    consecutive_failures: int = 0,
    backoff_until: str | None = None,
) -> MonitorRuntimeState:
    return MonitorRuntimeState(
        model_key=model_key,
        bootstrap_status=bootstrap_status,
        last_drift_refresh_at=last_drift_refresh_at,
        next_drift_due_at=next_drift_due_at,
        consecutive_failures=consecutive_failures,
        backoff_until=backoff_until,
    )


# ---------------------------------------------------------------------------
# Cadence delta tests
# ---------------------------------------------------------------------------


class TestCadenceDeltas:
    def test_drift_hourly(self) -> None:
        assert _drift_cadence_delta("hourly") == timedelta(hours=1)

    def test_drift_6h(self) -> None:
        assert _drift_cadence_delta("6h") == timedelta(hours=6)

    def test_drift_daily(self) -> None:
        assert _drift_cadence_delta("daily") == timedelta(days=1)

    def test_drift_manual_returns_none(self) -> None:
        assert _drift_cadence_delta("manual") is None

    def test_performance_disabled_returns_none(self) -> None:
        assert _performance_cadence_delta("disabled") is None

    def test_performance_6h_3d(self) -> None:
        assert _performance_cadence_delta("6h_3d_repair") == timedelta(hours=6)

    def test_performance_daily_7d(self) -> None:
        assert _performance_cadence_delta("daily_7d_repair") == timedelta(days=1)

    def test_performance_daily_14d(self) -> None:
        assert _performance_cadence_delta("daily_14d_repair") == timedelta(days=1)

    def test_performance_repair_days(self) -> None:
        assert _performance_repair_days("6h_3d_repair") == 3
        assert _performance_repair_days("daily_7d_repair") == 7
        assert _performance_repair_days("daily_14d_repair") == 14
        assert _performance_repair_days("disabled") is None
        assert _performance_repair_days("manual") is None


# ---------------------------------------------------------------------------
# Timestamp coercion
# ---------------------------------------------------------------------------


class TestCoerceTimestamp:
    def test_iso_string(self) -> None:
        result = _coerce_timestamp("2026-01-15T10:00:00+00:00")
        assert isinstance(result, pd.Timestamp)

    def test_none_returns_none(self) -> None:
        assert _coerce_timestamp(None) is None

    def test_empty_string_returns_none(self) -> None:
        assert _coerce_timestamp("") is None

    def test_pandas_timestamp(self) -> None:
        ts = pd.Timestamp("2026-01-15", tz="UTC")
        assert _coerce_timestamp(ts) == ts


# ---------------------------------------------------------------------------
# Is-due logic
# ---------------------------------------------------------------------------


class TestIsDue:
    def test_none_is_not_due(self) -> None:
        """No next_due_at means the monitor hasn't been scheduled yet."""
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _is_due(None, now) is False

    def test_past_due(self) -> None:
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _is_due("2026-01-15T11:00:00+00:00", now) is True

    def test_not_yet_due(self) -> None:
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _is_due("2026-01-15T13:00:00+00:00", now) is False


# ---------------------------------------------------------------------------
# Failed-recently / backoff
# ---------------------------------------------------------------------------


class TestFailedRecently:
    def test_no_failures(self) -> None:
        state = _make_state(consecutive_failures=0)
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _failed_recently(state, now) is False

    def test_backoff_active(self) -> None:
        state = _make_state(
            consecutive_failures=2,
            backoff_until="2026-01-15T13:00:00+00:00",
        )
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _failed_recently(state, now) is True

    def test_backoff_expired(self) -> None:
        state = _make_state(
            consecutive_failures=2,
            backoff_until="2026-01-15T11:00:00+00:00",
        )
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _failed_recently(state, now) is False

    def test_backoff_exact_boundary(self) -> None:
        state = _make_state(
            consecutive_failures=2,
            backoff_until="2026-01-15T12:00:00+00:00",
        )
        now = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        assert _failed_recently(state, now) is False


# ---------------------------------------------------------------------------
# Bootstrap range
# ---------------------------------------------------------------------------


class TestBootstrapRange:
    def test_rolling_baseline(self) -> None:
        config = _make_config(baseline_n_days=7)
        latest = pd.Timestamp("2026-01-20")
        start, end = _bootstrap_range(config, latest)
        assert start is not None
        assert end is not None
        # End should be close to latest
        assert end == "2026-01-20"


# ---------------------------------------------------------------------------
# Schedule state transitions
# ---------------------------------------------------------------------------


class TestScheduleStateAfterSuccess:
    def test_drift_success_sets_next_due(self) -> None:
        config = _make_config(drift_cadence="daily")
        state = _make_state()
        completed = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        new_state = _schedule_state_after_success(
            config,
            state,
            scope="drift_quality",
            completed_at=completed,
            label_watermark=None,
        )
        assert new_state.last_drift_refresh_at is not None
        assert new_state.next_drift_due_at is not None
        assert new_state.consecutive_failures == 0
        assert new_state.last_run_status == "completed"

    def test_bootstrap_success_marks_completed(self) -> None:
        config = _make_config()
        state = _make_state(bootstrap_status="pending")
        completed = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        new_state = _schedule_state_after_success(
            config,
            state,
            scope="bootstrap",
            completed_at=completed,
            label_watermark=None,
        )
        assert new_state.bootstrap_status == "completed"


class TestScheduleStateAfterFailure:
    def test_failure_increments_counter(self) -> None:
        state = _make_state(consecutive_failures=1)
        completed = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
        new_state = _schedule_state_after_failure(
            state,
            completed_at=completed,
            error_message="test error",
        )
        assert new_state.consecutive_failures == 2
        assert new_state.last_run_status == "failed"
        assert new_state.last_run_error == "test error"
        assert new_state.backoff_until is not None


# ---------------------------------------------------------------------------
# Batch result aggregation
# ---------------------------------------------------------------------------


class TestRefreshBatchResult:
    def test_empty_batch(self) -> None:
        batch = RefreshBatchResult(requested_scope="scheduler", requested_mode="auto", results=())
        assert batch.models == 0
        assert batch.drift_rows == 0
        assert batch.performance_rows == 0
        assert batch.incident_rows == 0

    def test_aggregation(self) -> None:
        r1 = MonitorRefreshResult(
            model_key="a",
            scope="drift_quality",
            status="completed",
            counts=RefreshCounts(
                models=1, drift_rows=10, quality_rows=5, performance_rows=3, incident_rows=2
            ),
        )
        r2 = MonitorRefreshResult(
            model_key="b",
            scope="drift_quality",
            status="completed",
            counts=RefreshCounts(
                models=1, drift_rows=20, quality_rows=8, performance_rows=0, incident_rows=1
            ),
        )
        batch = RefreshBatchResult(
            requested_scope="scheduler", requested_mode="auto", results=(r1, r2)
        )
        assert batch.models == 2
        assert batch.drift_rows == 30
        assert batch.quality_rows == 13
        assert batch.performance_rows == 3
        assert batch.incident_rows == 3

    def test_failed_result_still_aggregates(self) -> None:
        r = MonitorRefreshResult(
            model_key="x",
            scope="bootstrap",
            status="failed",
            counts=RefreshCounts(
                models=1, drift_rows=0, quality_rows=0, performance_rows=0, incident_rows=0
            ),
            error="boom",
        )
        batch = RefreshBatchResult(requested_scope="bootstrap", requested_mode="auto", results=(r,))
        assert batch.models == 1
        assert batch.drift_rows == 0


# ---------------------------------------------------------------------------
# Runner-to-writer daily fact table preservation
# ---------------------------------------------------------------------------


class _RecordingDailyFactRepository:
    def __init__(
        self,
        config: MonitorConfig,
        frame: pd.DataFrame,
        *,
        runtime_state: MonitorRuntimeState | None = None,
        existing_window_keys: set[tuple[str, str, str, str]] | None = None,
    ) -> None:
        self.config = config
        self.frame = frame
        self.runtime_state = runtime_state
        self.existing_window_keys = set(existing_window_keys or set())
        self.replaced_results: list[tuple[str, RefreshResult]] = []
        self.appended_results: list[tuple[str, RefreshResult]] = []
        self.completed_runs: list[dict[str, object]] = []
        self._run_counter = 0

    def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
        assert status == "active"
        return [self.config]

    def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
        assert model_key == self.config.model_key
        return self.runtime_state

    def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
        self.runtime_state = state

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        assert model_key == self.config.model_key
        return set(self.existing_window_keys)

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, object]]:
        assert model_key == self.config.model_key
        return {}

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        del config, feature_columns, sample_rows_per_day, max_total_rows
        frame = self.frame.copy()
        dates = pd.to_datetime(frame["event_ts"]).dt.date
        if start_date:
            frame = frame[dates >= pd.Timestamp(start_date).date()]
        if end_date:
            frame = frame[dates <= pd.Timestamp(end_date).date()]
        return frame.reset_index(drop=True)

    def start_refresh_run(self, **kwargs: object) -> str:
        del kwargs
        self._run_counter += 1
        return f"run-{self._run_counter}"

    def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
        payload: dict[str, object] = {"run_id": run_id}
        payload.update(kwargs)
        self.completed_runs.append(payload)

    def replace_all_refresh_results(
        self,
        model_key: str,
        result: RefreshResult,
        source_run_id: str | None = None,
    ) -> None:
        del source_run_id
        self.replaced_results.append((model_key, result))

    def append_refresh_result(
        self,
        model_key: str,
        result: RefreshResult,
        source_run_id: str | None = None,
    ) -> None:
        del source_run_id
        self.appended_results.append((model_key, result))


def _four_day_classification_frame() -> pd.DataFrame:
    start = datetime(2026, 1, 1)
    predictions_pattern = [0, 1, 1, 0]
    labels_pattern = [1, 1, 0, 0]
    rows: list[dict[str, object]] = []
    for day in range(4):
        for idx in range(100):
            rows.append(
                {
                    "event_ts": start + timedelta(days=day, minutes=idx),
                    "prediction": predictions_pattern[idx % 4],
                    "label": labels_pattern[idx % 4],
                    "amount": float(idx),
                }
            )
    return pd.DataFrame(rows)


class TestDailyFactTablePersistence:
    def test_bootstrap_preserves_class_profiles_and_daily_label_metrics(self) -> None:
        config = MonitorConfig(
            model_key="fraud_daily_facts",
            display_name="Fraud Daily Facts",
            source_table="catalog.schema.inference",
            contract=InferenceContract(
                timestamp_col="event_ts",
                prediction_col="prediction",
                label_col="label",
                feature_columns=("amount",),
            ),
            baseline=BaselinePolicy(kind="rolling", n_days=2),
            problem_type="classification",
            performance_cadence_preset="daily_7d_repair",
        )
        repository = _RecordingDailyFactRepository(config, _four_day_classification_frame())

        batch = run_refresh_cycle(repository, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.models == 1
        assert len(repository.replaced_results) == 1
        _, written = repository.replaced_results[0]
        assert len(written.daily_class_quality_profile_rows) == 16
        assert len(written.daily_class_feature_profile_rows) == 16
        assert len(written.daily_label_metric_rows) == 4
        assert all(
            row["tp"] == 25 and row["fp"] == 25 and row["fn"] == 25 and row["tn"] == 25
            for row in written.daily_label_metric_rows
        )

    def test_incremental_drift_preserves_class_profile_rows(self) -> None:
        config = MonitorConfig(
            model_key="fraud_daily_facts",
            display_name="Fraud Daily Facts",
            source_table="catalog.schema.inference",
            contract=InferenceContract(
                timestamp_col="event_ts",
                prediction_col="prediction",
                label_col="label",
                feature_columns=("amount",),
            ),
            baseline=BaselinePolicy(kind="rolling", n_days=2),
            problem_type="classification",
            performance_cadence_preset="daily_7d_repair",
        )
        state = MonitorRuntimeState(
            model_key="fraud_daily_facts",
            bootstrap_status="completed",
            last_drift_refresh_at="2026-01-03T12:00:00+00:00",
            next_drift_due_at="2026-01-03T18:00:00+00:00",
        )
        repository = _RecordingDailyFactRepository(
            config,
            _four_day_classification_frame(),
            runtime_state=state,
        )

        batch = run_refresh_cycle(repository, scope="drift_quality")  # type: ignore[arg-type]

        assert batch.models == 1
        assert len(repository.appended_results) == 1
        _, written = repository.appended_results[0]
        assert len(written.daily_class_quality_profile_rows) == 16
        assert len(written.daily_class_feature_profile_rows) == 16

    def test_performance_repair_persists_label_only_metrics_when_performance_bins_empty(
        self,
    ) -> None:
        config = MonitorConfig(
            model_key="categorical_label_repair",
            display_name="Categorical Label Repair",
            source_table="catalog.schema.inference",
            contract=InferenceContract(
                timestamp_col="event_ts",
                prediction_col="prediction",
                label_col="label",
                feature_columns=("channel",),
                categorical_columns=("channel",),
            ),
            baseline=BaselinePolicy(kind="rolling", n_days=2),
            problem_type="classification",
            performance_cadence_preset="daily_7d_repair",
        )
        frame = _four_day_classification_frame().assign(channel="web")
        state = MonitorRuntimeState(
            model_key="categorical_label_repair",
            bootstrap_status="completed",
            last_drift_refresh_at="2026-01-04T00:00:00+00:00",
            next_performance_due_at="2026-01-04T00:00:00+00:00",
        )
        repository = _RecordingDailyFactRepository(config, frame, runtime_state=state)

        batch = run_refresh_cycle(repository, scope="performance_repair")  # type: ignore[arg-type]

        assert batch.models == 1
        assert repository.completed_runs[-1]["status"] == "completed"
        assert len(repository.appended_results) == 1
        _, written = repository.appended_results[0]
        assert written.drift_rows == []
        assert written.performance_rows == []
        assert len(written.daily_label_metric_rows) == 4


# ---------------------------------------------------------------------------
# Pre-read watermark, post-publish isolation, concurrency & scheduling guards
# ---------------------------------------------------------------------------


def _labeled_bootstrap_config(model_key: str = "fraud_labeled") -> MonitorConfig:
    return MonitorConfig(
        model_key=model_key,
        display_name=model_key,
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        baseline=BaselinePolicy(kind="rolling", n_days=2),
        problem_type="classification",
        performance_cadence_preset="daily_7d_repair",
    )


class TestPublicationIsolationAndWatermarkCapture:
    def test_watermark_is_captured_before_loading_source_data(self) -> None:
        config = _labeled_bootstrap_config()
        events: list[str] = []

        class _OrderTrackingRepo(_RecordingDailyFactRepository):
            def __init__(self) -> None:
                super().__init__(config, _four_day_classification_frame())
                self.watermark_calls = 0

            def get_source_date_range(self, cfg: MonitorConfig) -> tuple[str | None, str | None]:
                del cfg
                return "2026-01-01", "2026-01-04"

            def get_label_watermark(
                self,
                cfg: MonitorConfig,
                *,
                start_date: str | None = None,
                end_date: str | None = None,
            ) -> str | None:
                del cfg, start_date, end_date
                self.watermark_calls += 1
                events.append("get_label_watermark")
                return f"2026-01-04T01:00:00|{self.watermark_calls * 100}"

            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                events.append("load_monitor_frame")
                return super().load_monitor_frame(*args, **kwargs)

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                events.append(f"complete:{kwargs.get('status')}:{kwargs.get('publish', False)}")
                super().complete_refresh_run(run_id, **kwargs)

        repo = _OrderTrackingRepo()
        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.models == 1
        assert batch.failed_models == 0
        assert repo.watermark_calls == 1
        assert events.index("get_label_watermark") < events.index("load_monitor_frame")
        assert events.index("get_label_watermark") < events.index("complete:completed:True")
        assert repo.runtime_state is not None
        assert repo.runtime_state.last_label_watermark == "2026-01-04T01:00:00|100"

    def test_watermark_failure_before_publish_marks_run_failed_once_without_publishing(
        self,
    ) -> None:
        config = _labeled_bootstrap_config()

        class _FailingWatermarkRepo(_RecordingDailyFactRepository):
            def get_source_date_range(self, cfg: MonitorConfig) -> tuple[str | None, str | None]:
                del cfg
                return "2026-01-01", "2026-01-04"

            def get_label_watermark(self, *args, **kwargs) -> str | None:
                del args, kwargs
                raise RuntimeError("label table temporarily unavailable")

        repo = _FailingWatermarkRepo(config, _four_day_classification_frame())
        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.models == 0
        assert batch.failed_models == 1
        assert batch.failed_model_keys == (config.model_key,)
        assert repo.replaced_results == []
        assert len(repo.completed_runs) == 1
        assert repo.completed_runs[0]["status"] == "failed"
        assert repo.completed_runs[0].get("publish", False) is False
        assert "label table temporarily unavailable" in str(repo.completed_runs[0]["error_message"])

    @pytest.mark.parametrize(
        "failing_step",
        [
            "upsert_monitor_runtime_state",
            "prune_published_generations",
            "_sync_read_model",
        ],
    )
    def test_post_publish_bookkeeping_failure_never_marks_published_run_failed(
        self, failing_step: str
    ) -> None:
        config = _labeled_bootstrap_config()

        class _PostPublishFailureRepo(_RecordingDailyFactRepository):
            def __init__(self) -> None:
                super().__init__(config, _four_day_classification_frame())
                self._published_seen = False

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                if kwargs.get("publish"):
                    self._published_seen = True
                super().complete_refresh_run(run_id, **kwargs)

            def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
                if failing_step == "upsert_monitor_runtime_state" and self._published_seen:
                    raise RuntimeError("runtime state warehouse timeout")
                super().upsert_monitor_runtime_state(state)

            def prune_published_generations(self, model_key: str, *, keep: int = 2) -> None:
                del model_key, keep
                if failing_step == "prune_published_generations":
                    raise RuntimeError("prune lock conflict")

            def _sync_read_model(self) -> None:
                if failing_step == "_sync_read_model":
                    raise RuntimeError("lakebase unavailable")

        repo = _PostPublishFailureRepo()
        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.models == 1
        assert batch.succeeded_models == 1
        assert batch.failed_models == 0
        assert len(repo.completed_runs) == 1
        assert repo.completed_runs[0]["status"] == "completed"
        assert repo.completed_runs[0]["publish"] is True
        all_post_publish_errors = (
            *batch.results[0].post_publish_errors,
            *batch.post_publish_errors,
        )
        assert any(all_post_publish_errors)

    def test_failure_bookkeeping_error_preserves_original_root_cause_and_run_id(self) -> None:
        config = _labeled_bootstrap_config()

        class _DoubleFailureRepo(_RecordingDailyFactRepository):
            def get_source_date_range(self, cfg: MonitorConfig) -> tuple[str | None, str | None]:
                del cfg
                raise RuntimeError("original source read failure")

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                del run_id, kwargs
                raise RuntimeError("secondary complete_refresh_run error")

            def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
                if state.last_run_status == "failed":
                    raise RuntimeError("secondary runtime_state error")
                super().upsert_monitor_runtime_state(state)

        repo = _DoubleFailureRepo(config, _four_day_classification_frame())
        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.failed_models == 1
        assert batch.results[0].status == "failed"
        assert batch.results[0].run_id == "run-1"
        assert batch.results[0].error == "original source read failure"


class TestExponentialBackoff:
    def test_backoff_grows_exponentially_and_caps_at_24_hours(self) -> None:
        original = settings.refresh_failure_backoff_minutes
        object.__setattr__(settings, "refresh_failure_backoff_minutes", 30)
        try:
            assert _failure_backoff_minutes(1) == 30
            assert _failure_backoff_minutes(2) == 60
            assert _failure_backoff_minutes(3) == 120
            assert _failure_backoff_minutes(4) == 240
            assert _failure_backoff_minutes(5) == 480
            assert _failure_backoff_minutes(6) == 960
            assert _failure_backoff_minutes(7) == 1440
            assert _failure_backoff_minutes(10) == 1440

            completed = pd.Timestamp("2026-01-15T12:00:00", tz="UTC")
            first = _schedule_state_after_failure(
                _make_state(consecutive_failures=0),
                completed_at=completed,
                error_message="err1",
            )
            second = _schedule_state_after_failure(
                first,
                completed_at=completed,
                error_message="err2",
            )
            third = _schedule_state_after_failure(
                second,
                completed_at=completed,
                error_message="err3",
            )
            assert first.backoff_until == "2026-01-15T12:30:00+00:00"
            assert second.backoff_until == "2026-01-15T13:00:00+00:00"
            assert third.backoff_until == "2026-01-15T14:00:00+00:00"
        finally:
            object.__setattr__(settings, "refresh_failure_backoff_minutes", original)


class TestConcurrencyAndSchedulingGuards:
    def test_running_check_blocks_overlapping_run_across_all_scopes(self, monkeypatch) -> None:
        now = pd.Timestamp("2026-01-20T12:00:00", tz="UTC")
        monkeypatch.setattr(refresh_runner_module, "_utc_now", lambda: now)
        config = _labeled_bootstrap_config("shared_model")
        state = MonitorRuntimeState(
            model_key="shared_model",
            bootstrap_status="completed",
            next_drift_due_at="2026-01-20T10:00:00+00:00",
            next_performance_due_at="2026-01-20T10:00:00+00:00",
        )

        class _CrossScopeRunningRepo(_RecordingDailyFactRepository):
            def get_latest_refresh_run(
                self,
                model_key: str,
                scope: str | None = None,
                statuses: tuple[str, ...] | None = None,
            ) -> dict[str, object] | None:
                if (
                    model_key == "shared_model"
                    and statuses == ("running",)
                    and scope in (None, "drift_quality")
                ):
                    return {"run_id": "active-drift-run", "scope": "drift_quality"}
                return None

        repo = _CrossScopeRunningRepo(
            config,
            _four_day_classification_frame(),
            runtime_state=state,
        )

        perf_batch = run_refresh_cycle(repo, scope="performance_repair")  # type: ignore[arg-type]
        explicit_batch = run_refresh_cycle(
            repo,
            model_key="shared_model",
            scope="bootstrap",
        )  # type: ignore[arg-type]

        assert perf_batch.selected_models == 0
        assert explicit_batch.selected_models == 0
        assert explicit_batch.missing_requested_model_key is False
        assert repo.completed_runs == []

    def test_empty_pending_bootstraps_do_not_starve_sixth_healthy_monitor(
        self, monkeypatch
    ) -> None:
        now_box = {"now": pd.Timestamp("2026-01-20T12:00:00", tz="UTC")}
        monkeypatch.setattr(refresh_runner_module, "_utc_now", lambda: now_box["now"])

        configs = [_labeled_bootstrap_config(f"empty_monitor_{index}") for index in range(1, 6)]
        configs.append(_labeled_bootstrap_config("healthy_monitor_6"))
        healthy_frame = _four_day_classification_frame()
        empty_frame = pd.DataFrame(columns=["event_ts", "prediction", "label", "amount"])

        class _StarvationRepo:
            def __init__(self) -> None:
                self.states: dict[str, MonitorRuntimeState] = {}
                self.replaced: list[str] = []
                self._counter = 0

            def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
                assert status == "active"
                return list(configs)

            def list_monitor_runtime_states(
                self, model_keys: list[str]
            ) -> dict[str, MonitorRuntimeState]:
                return {key: self.states[key] for key in model_keys if key in self.states}

            def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
                return self.states.get(model_key)

            def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
                self.states[state.model_key] = state

            def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
                del model_key
                return set()

            def get_current_incident_state(
                self, model_key: str
            ) -> dict[tuple[str, str, str], dict[str, object]]:
                del model_key
                return {}

            def load_monitor_frame(self, config: MonitorConfig, **kwargs) -> pd.DataFrame:
                del kwargs
                if config.model_key.startswith("healthy_monitor_"):
                    return healthy_frame.copy()
                return empty_frame

            def start_refresh_run(self, **kwargs: object) -> str:
                del kwargs
                self._counter += 1
                return f"run-{self._counter}"

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                del run_id, kwargs

            def replace_all_refresh_results(
                self, model_key: str, result: RefreshResult, source_run_id: str | None = None
            ) -> None:
                del result, source_run_id
                self.replaced.append(model_key)

            def append_refresh_result(
                self, model_key: str, result: RefreshResult, source_run_id: str | None = None
            ) -> None:
                del model_key, result, source_run_id

        repo = _StarvationRepo()
        original_limit = settings.max_bootstraps_per_run
        object.__setattr__(settings, "max_bootstraps_per_run", 5)
        try:
            # First run skips the 5 empty monitors and puts them in cooldown.
            first_batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
            assert first_batch.selected_models == 5
            assert first_batch.skipped_models == 5
            assert repo.replaced == []

            # Next run within the 1h cooldown skips all 5 empty monitors and bootstraps monitor 6.
            now_box["now"] = pd.Timestamp("2026-01-20T12:30:00", tz="UTC")
            second_batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
            assert [r.model_key for r in second_batch.results] == ["healthy_monitor_6"]
            assert second_batch.succeeded_models == 1
            assert repo.replaced == ["healthy_monitor_6"]

            # Even after the 1h cooldown expires on the next hourly cron, a newly onboarded
            # monitor jumps ahead of previously skipped empty monitors.
            configs.append(_labeled_bootstrap_config("healthy_monitor_7"))
            now_box["now"] = pd.Timestamp("2026-01-20T13:05:00", tz="UTC")
            third_batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
            selected_keys = [r.model_key for r in third_batch.results]
            assert "healthy_monitor_7" in selected_keys
        finally:
            object.__setattr__(settings, "max_bootstraps_per_run", original_limit)

    def test_stale_run_cleanup_does_not_overwrite_newer_runtime_state(self) -> None:
        now = pd.Timestamp("2026-01-20T12:00:00", tz="UTC")
        newer_state = MonitorRuntimeState(
            model_key="fresh_model",
            bootstrap_status="completed",
            last_run_status="completed",
            last_run_started_at="2026-01-20T11:00:00+00:00",
            last_run_completed_at="2026-01-20T11:05:00+00:00",
            consecutive_failures=0,
        )

        class _StaleGuardRepo:
            def __init__(self) -> None:
                self.completed_runs: list[dict[str, object]] = []
                self.upserted_states: list[MonitorRuntimeState] = []

            def get_stale_running_refresh_runs(
                self, started_before: str
            ) -> list[dict[str, object]]:
                assert started_before
                return [
                    {
                        "run_id": "old-stale-run",
                        "model_key": "fresh_model",
                        "started_at": "2026-01-20T04:00:00+00:00",
                    }
                ]

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                self.completed_runs.append({"run_id": run_id, **kwargs})

            def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
                assert model_key == "fresh_model"
                return newer_state

            def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
                self.upserted_states.append(state)

        repo = _StaleGuardRepo()
        _reconcile_stale_running_runs(repo, now)  # type: ignore[arg-type]

        assert len(repo.completed_runs) == 1
        assert repo.completed_runs[0]["run_id"] == "old-stale-run"
        assert repo.completed_runs[0]["status"] == "failed"
        assert repo.upserted_states == []

    def test_parallel_workers_close_forked_warehouse_on_success_and_failure(
        self, monkeypatch
    ) -> None:
        configs = [
            _labeled_bootstrap_config("worker_ok"),
            _labeled_bootstrap_config("worker_fail"),
        ]
        closed_warehouses: list[str] = []

        class _ClosableWarehouse:
            def __init__(self, label: str) -> None:
                self.label = label

            def close(self) -> None:
                closed_warehouses.append(self.label)

        class _ParentRepo:
            def __init__(self) -> None:
                self._warehouse = _ClosableWarehouse("parent")
                self._fork_count = 0

            def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
                assert status == "active"
                return list(configs)

            def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
                del model_key
                return set()

            def fork_for_worker(self):
                self._fork_count += 1
                worker = _ParentRepo()
                worker._warehouse = _ClosableWarehouse(f"worker-{self._fork_count}")
                return worker

        def _fake_execute(worker_repo, target, *, requested_mode: str) -> MonitorRefreshResult:
            del worker_repo, requested_mode
            if target.config.model_key == "worker_fail":
                raise RuntimeError("worker crashed")
            return MonitorRefreshResult(
                model_key=target.config.model_key,
                scope=target.scope,
                status="completed",
                counts=RefreshCounts(
                    models=1, drift_rows=1, quality_rows=0, performance_rows=0, incident_rows=0
                ),
                run_id="run-ok",
            )

        monkeypatch.setattr(refresh_runner_module, "_execute_target", _fake_execute)
        original_workers = settings.max_parallel_refresh_workers
        object.__setattr__(settings, "max_parallel_refresh_workers", 2)
        try:
            batch = run_refresh_cycle(_ParentRepo(), scope="bootstrap")  # type: ignore[arg-type]
        finally:
            object.__setattr__(settings, "max_parallel_refresh_workers", original_workers)

        assert batch.succeeded_models == 1
        assert batch.failed_models == 1
        assert sorted(closed_warehouses) == ["worker-1", "worker-2"]
        assert "parent" not in closed_warehouses

    def test_explicit_missing_model_key_marks_batch_as_missing_target(self) -> None:
        config = _labeled_bootstrap_config("existing_model")
        repo = _RecordingDailyFactRepository(config, _four_day_classification_frame())

        batch = run_refresh_cycle(
            repo,
            model_key="nonexistent_model",
            scope="bootstrap",
        )  # type: ignore[arg-type]

        assert batch.selected_models == 0
        assert batch.missing_requested_model_key is True
        assert batch.has_failures is True


class TestRefreshStageTimingTelemetry:
    def test_completed_run_measures_stage_timings_and_total_duration(self, monkeypatch) -> None:
        clock_ticks = iter([10.0, 11.2, 14.7, 16.2, 17.0])
        monkeypatch.setattr(refresh_runner_module, "_monotonic", lambda: next(clock_ticks))
        config = _labeled_bootstrap_config("timed_model")
        repo = _RecordingDailyFactRepository(config, _four_day_classification_frame())

        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.succeeded_models == 1
        assert len(repo.completed_runs) == 1
        recorded = repo.completed_runs[0]
        assert recorded["status"] == "completed"
        assert recorded["source_metadata_ms"] == 1200
        assert recorded["daily_profiles_ms"] == 3500
        assert recorded["derivation_ms"] == 1500
        assert recorded["persistence_ms"] == 800
        assert recorded["total_duration_ms"] == 7000

    def test_failed_and_skipped_runs_record_partial_stage_and_total_timings(
        self, monkeypatch
    ) -> None:
        skip_ticks = iter([5.0, 5.45])
        monkeypatch.setattr(refresh_runner_module, "_monotonic", lambda: next(skip_ticks))
        config = _labeled_bootstrap_config("empty_timed_model")
        empty_frame = pd.DataFrame(columns=["event_ts", "prediction", "label", "amount"])
        skip_repo = _RecordingDailyFactRepository(config, empty_frame)

        skip_batch = run_refresh_cycle(skip_repo, scope="bootstrap")  # type: ignore[arg-type]

        assert skip_batch.skipped_models == 1
        skip_recorded = skip_repo.completed_runs[0]
        assert skip_recorded["status"] == "skipped"
        assert skip_recorded["source_metadata_ms"] == 450
        assert skip_recorded["daily_profiles_ms"] is None
        assert skip_recorded["derivation_ms"] is None
        assert skip_recorded["persistence_ms"] is None
        assert skip_recorded["total_duration_ms"] == 450

        fail_ticks = iter([20.0, 20.5, 22.0])
        monkeypatch.setattr(refresh_runner_module, "_monotonic", lambda: next(fail_ticks))

        class _FailingProfilesRepo(_RecordingDailyFactRepository):
            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                del args, kwargs
                raise RuntimeError("profile query failed")

            def get_source_date_range(self, cfg: MonitorConfig) -> tuple[str | None, str | None]:
                del cfg
                return "2026-01-01", "2026-01-04"

            def get_source_profile(
                self,
                cfg: MonitorConfig,
                *,
                start_date: str | None = None,
                end_date: str | None = None,
            ) -> dict[str, object]:
                del cfg
                return {
                    "total_rows": 400,
                    "min_date": start_date or "2026-01-01",
                    "max_date": end_date or "2026-01-04",
                    "prediction_mean": 0.5,
                    "prediction_std": 0.1,
                    "daily_volume": {"2026-01-04": 100},
                    "null_rates": {"amount": 0.0},
                    "label_row_count": 400,
                }

        fail_repo = _FailingProfilesRepo(config, _four_day_classification_frame())
        fail_batch = run_refresh_cycle(fail_repo, scope="bootstrap")  # type: ignore[arg-type]

        assert fail_batch.failed_models == 1
        fail_recorded = fail_repo.completed_runs[0]
        assert fail_recorded["status"] == "failed"
        assert fail_recorded["source_metadata_ms"] == 500
        assert fail_recorded["daily_profiles_ms"] == 1500
        assert fail_recorded["derivation_ms"] is None
        assert fail_recorded["persistence_ms"] is None
        assert fail_recorded["total_duration_ms"] == 2000

    def test_minimal_complete_refresh_run_signature_remains_compatible(self) -> None:
        config = _labeled_bootstrap_config("legacy_double_model")

        class _StrictLegacySignatureRepo(_RecordingDailyFactRepository):
            def complete_refresh_run(
                self,
                run_id: str,
                *,
                status: str,
                window_count: int = 0,
                drift_row_count: int = 0,
                quality_row_count: int = 0,
                performance_row_count: int = 0,
                incident_row_count: int = 0,
                error_message: str = "",
                generation_id: str | None = None,
                publish: bool = False,
            ) -> None:
                self.completed_runs.append(
                    {
                        "run_id": run_id,
                        "status": status,
                        "window_count": window_count,
                        "drift_row_count": drift_row_count,
                        "quality_row_count": quality_row_count,
                        "performance_row_count": performance_row_count,
                        "incident_row_count": incident_row_count,
                        "error_message": error_message,
                        "generation_id": generation_id,
                        "publish": publish,
                    }
                )

        repo = _StrictLegacySignatureRepo(config, _four_day_classification_frame())
        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.succeeded_models == 1
        assert len(repo.completed_runs) == 1
        assert repo.completed_runs[0]["status"] == "completed"
        assert repo.completed_runs[0]["publish"] is True


# ---------------------------------------------------------------------------
# Verified publication, startup cleanup, and per-model lease ownership tests
# ---------------------------------------------------------------------------


class _LeaseBackedRepository:
    """Thread-safe repository double implementing per-model lease & conditional run transitions."""

    def __init__(
        self,
        configs: list[MonitorConfig],
        frames: dict[str, pd.DataFrame],
        *,
        runtime_states: dict[str, MonitorRuntimeState] | None = None,
    ) -> None:
        self.configs = list(configs)
        self.frames = dict(frames)
        self._lock = threading.RLock()
        self.runtime_states: dict[str, MonitorRuntimeState] = dict(runtime_states or {})
        self.leases: dict[str, dict[str, object]] = {}
        self.runs: dict[str, dict[str, object]] = {}
        self.started_run_ids: list[str] = []
        self.completed_calls: list[dict[str, object]] = []
        self.published_generations: list[tuple[str, str]] = []
        self.replaced_calls: list[tuple[str, str | None]] = []
        self.appended_calls: list[tuple[str, str | None]] = []
        self.prune_calls: list[tuple[str, int]] = []
        self.sync_calls = 0
        self.release_calls: list[tuple[str, str, int | None]] = []
        self.upserted_states: list[MonitorRuntimeState] = []

    def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
        assert status == "active"
        return list(self.configs)

    def list_monitor_runtime_states(self, model_keys: list[str]) -> dict[str, MonitorRuntimeState]:
        with self._lock:
            return {
                key: self.runtime_states[key] for key in model_keys if key in self.runtime_states
            }

    def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
        with self._lock:
            return self.runtime_states.get(model_key)

    def upsert_monitor_runtime_state(
        self,
        state: MonitorRuntimeState,
        *,
        expected_owner_run_id: str | None = None,
        expected_owner_revision: int | None = None,
    ) -> None:
        with self._lock:
            lease = self.leases.get(state.model_key)
            if expected_owner_run_id is not None and lease is not None:
                cur_owner = str(lease.get("owner_run_id") or "")
                cur_rev = lease.get("owner_revision")
                if expected_owner_revision is not None:
                    expected_rev = int(expected_owner_revision)
                    allowed = (
                        cur_owner == expected_owner_run_id
                        and cur_rev is not None
                        and int(cur_rev) == expected_rev
                    )
                else:
                    allowed = not cur_owner or cur_owner == expected_owner_run_id
                if not allowed:
                    return
            self.runtime_states[state.model_key] = state
            self.upserted_states.append(state)

    def acquire_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        lease_seconds: int,
        now: str | None = None,
    ) -> int | None:
        now_ts = pd.Timestamp(now) if now else pd.Timestamp.now(tz="UTC")
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        expires_ts = now_ts + timedelta(seconds=max(int(lease_seconds), 1))
        with self._lock:
            lease = self.leases.get(model_key)
            if lease is None:
                self.leases[model_key] = {
                    "owner_run_id": run_id,
                    "owner_revision": 1,
                    "lease_expires_at": expires_ts,
                }
                return 1
            cur_owner = str(lease.get("owner_run_id") or "")
            cur_exp = lease.get("lease_expires_at")
            if (
                not cur_owner
                or cur_owner == run_id
                or cur_exp is None
                or pd.Timestamp(cur_exp) <= now_ts
            ):
                next_rev = int(lease.get("owner_revision") or 0) + 1
                lease["owner_run_id"] = run_id
                lease["owner_revision"] = next_rev
                lease["lease_expires_at"] = expires_ts
                return next_rev
            return None

    def verify_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        owner_revision: int,
        now: str | None = None,
    ) -> bool:
        now_ts = pd.Timestamp(now) if now else pd.Timestamp.now(tz="UTC")
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        with self._lock:
            lease = self.leases.get(model_key)
            if lease is None:
                return False
            if str(lease.get("owner_run_id") or "") != run_id:
                return False
            if int(lease.get("owner_revision") or 0) != int(owner_revision):
                return False
            cur_exp = lease.get("lease_expires_at")
            if cur_exp is None or pd.Timestamp(cur_exp) <= now_ts:
                return False
            return True

    def release_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        owner_revision: int | None = None,
    ) -> None:
        with self._lock:
            self.release_calls.append((model_key, run_id, owner_revision))
            lease = self.leases.get(model_key)
            if lease is None:
                return
            if str(lease.get("owner_run_id") or "") != run_id:
                return
            current_revision = int(lease.get("owner_revision") or 0)
            if owner_revision is not None and current_revision > int(owner_revision):
                return
            lease["owner_run_id"] = ""
            lease["owner_revision"] = current_revision + 1
            lease["lease_expires_at"] = None

    def has_running_refresh_run(self, model_key: str) -> bool:
        with self._lock:
            return any(
                row["model_key"] == model_key and row["status"] == "running"
                for row in self.runs.values()
            )

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        del model_key
        return set()

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, object]]:
        del model_key
        return {}

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        del feature_columns, sample_rows_per_day, max_total_rows
        frame = self.frames[config.model_key].copy()
        dates = pd.to_datetime(frame["event_ts"]).dt.date
        if start_date:
            frame = frame[dates >= pd.Timestamp(start_date).date()]
        if end_date:
            frame = frame[dates <= pd.Timestamp(end_date).date()]
        return frame.reset_index(drop=True)

    def start_refresh_run(
        self,
        *,
        model_key: str,
        requested_mode: str,
        run_kind: str,
        scope: str = "bootstrap",
        scheduled_at: str | None = None,
        run_id: str | None = None,
        **kwargs: object,
    ) -> str:
        del requested_mode, run_kind, scheduled_at, kwargs
        with self._lock:
            resolved_id = str(run_id or "").strip() or f"run-{len(self.started_run_ids) + 1}"
            self.started_run_ids.append(resolved_id)
            self.runs[resolved_id] = {
                "run_id": resolved_id,
                "model_key": model_key,
                "scope": scope,
                "status": "running",
                "generation_id": "",
                "published_at": None,
                "error_message": "",
            }
            return resolved_id

    def complete_refresh_run(self, run_id: str, **kwargs: object) -> bool:
        with self._lock:
            payload: dict[str, object] = {"run_id": run_id, **kwargs}
            self.completed_calls.append(payload)
            row = self.runs.get(run_id)
            if row is None:
                return False
            status = str(kwargs.get("status") or "")
            publish = bool(kwargs.get("publish", False))
            generation_id = str(kwargs.get("generation_id") or "")
            error_message = str(kwargs.get("error_message") or "")
            if row["status"] == "running":
                row["status"] = status
                row["error_message"] = error_message
                row["generation_id"] = generation_id
                if publish and status == "completed":
                    row["published_at"] = "2026-01-20T12:00:00+00:00"
                    self.published_generations.append((str(row["model_key"]), generation_id))
            if publish and status == "completed":
                return (
                    row["status"] == "completed"
                    and str(row["generation_id"]) == generation_id
                    and bool(row["published_at"])
                )
            if status == "failed":
                return row["status"] == "failed" and (
                    not error_message or str(row["error_message"]) == error_message
                )
            return row["status"] == status

    def replace_all_refresh_results(
        self, model_key: str, result: RefreshResult, source_run_id: str | None = None
    ) -> None:
        del result
        with self._lock:
            self.replaced_calls.append((model_key, source_run_id))

    def append_refresh_result(
        self, model_key: str, result: RefreshResult, source_run_id: str | None = None
    ) -> None:
        del result
        with self._lock:
            self.appended_calls.append((model_key, source_run_id))

    def prune_published_generations(self, model_key: str, *, keep: int = 2) -> None:
        with self._lock:
            self.prune_calls.append((model_key, keep))

    def _sync_read_model(self) -> None:
        with self._lock:
            self.sync_calls += 1


class TestVerifiedPublicationAndStaleReconciliation:
    def test_unconfirmed_publication_fails_without_pruning_syncing_or_marking_completed(
        self,
    ) -> None:
        config = _labeled_bootstrap_config("unconfirmed_model")

        class _UnconfirmedPublishRepo(_LeaseBackedRepository):
            def complete_refresh_run(self, run_id: str, **kwargs: object) -> bool:
                if kwargs.get("publish"):
                    # Simulate stale-run cleanup terminating the run right before publish.
                    self.runs[run_id]["status"] = "failed"
                    self.runs[run_id]["error_message"] = (
                        "Marked failed after exceeding stale-run timeout."
                    )
                    self.runtime_states[config.model_key] = MonitorRuntimeState(
                        model_key=config.model_key,
                        bootstrap_status="completed",
                        last_run_status="completed",
                        last_run_completed_at="2026-01-20T12:05:00+00:00",
                    )
                return super().complete_refresh_run(run_id, **kwargs)

        frame = _four_day_classification_frame()
        repo = _UnconfirmedPublishRepo([config], {config.model_key: frame})

        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.failed_models == 1
        assert batch.models == 0
        assert batch.succeeded_models == 0
        assert batch.results[0].status == "failed"
        assert "not confirmed" in str(batch.results[0].error).lower()
        assert repo.prune_calls == []
        assert repo.sync_calls == 0
        assert repo.published_generations == []
        # Must not call complete_refresh_run a second time with status="failed".
        assert len(repo.completed_calls) == 1
        assert repo.completed_calls[0]["publish"] is True
        # Must not clobber the newer runtime state with completed or stale failure.
        final_state = repo.runtime_states[config.model_key]
        assert final_state.last_run_status == "completed"
        assert final_state.last_run_completed_at == "2026-01-20T12:05:00+00:00"
        # Lease must still be released cleanly in finally.
        assert repo.leases[config.model_key]["owner_run_id"] == ""

    def test_stale_run_reconciliation_skips_runtime_state_when_complete_returns_false(self) -> None:
        now = pd.Timestamp("2026-01-20T12:00:00+00:00")
        existing_state = MonitorRuntimeState(
            model_key="raced_model",
            bootstrap_status="completed",
            last_run_status="running",
            last_run_started_at="2026-01-20T04:00:00+00:00",
            consecutive_failures=0,
        )

        class _RacedStaleRepo:
            def __init__(self) -> None:
                self.upserts: list[MonitorRuntimeState] = []
                self.releases: list[tuple[str, str]] = []

            def get_stale_running_refresh_runs(
                self, started_before: str
            ) -> list[dict[str, object]]:
                assert started_before
                return [
                    {
                        "run_id": "run-raced",
                        "model_key": "raced_model",
                        "started_at": "2026-01-20T04:00:00+00:00",
                    }
                ]

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> bool:
                assert run_id == "run-raced"
                assert kwargs["status"] == "failed"
                return False

            def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
                assert model_key == "raced_model"
                return existing_state

            def upsert_monitor_runtime_state(self, state: MonitorRuntimeState, **kwargs) -> None:
                del kwargs
                self.upserts.append(state)

            def release_refresh_lease(self, *, model_key: str, run_id: str, **kwargs) -> None:
                del kwargs
                self.releases.append((model_key, run_id))

        repo = _RacedStaleRepo()
        _reconcile_stale_running_runs(repo, now)  # type: ignore[arg-type]

        assert repo.upserts == []
        assert repo.releases == []

    def test_publish_readback_exception_after_commit_preserves_runtime_state(self) -> None:
        config = _labeled_bootstrap_config("readback_error_model")

        class _ReadbackErrorAfterCommitRepo(_LeaseBackedRepository):
            def complete_refresh_run(self, run_id: str, **kwargs: object) -> bool:
                if kwargs.get("publish"):
                    # Commit the publish transition, then fail during read-back confirmation.
                    super().complete_refresh_run(run_id, **kwargs)
                    raise RuntimeError("transient read-back verification timeout")
                return super().complete_refresh_run(run_id, **kwargs)

        frame = _four_day_classification_frame()
        repo = _ReadbackErrorAfterCommitRepo([config], {config.model_key: frame})

        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.failed_models == 1
        assert batch.models == 0
        run_id = batch.results[0].run_id
        assert run_id is not None
        # The committed publish in refresh_runs remains completed, and the except block's
        # conditional failed transition returned False, so runtime_state was NOT overwritten
        # with failed + backoff.
        assert repo.runs[run_id]["status"] == "completed"
        assert repo.published_generations == [(config.model_key, run_id)]
        final_state = repo.runtime_states[config.model_key]
        assert final_state.last_run_status == "running"
        assert final_state.backoff_until is None
        assert final_state.consecutive_failures == 0
        assert repo.leases[config.model_key]["owner_run_id"] == ""


class TestStartupFailureCleanup:
    def test_startup_runtime_state_failure_marks_run_failed_releases_lease_and_allows_retry(
        self,
    ) -> None:
        config = _labeled_bootstrap_config("startup_fail_model")

        class _InitialRunningUpsertFailureRepo(_LeaseBackedRepository):
            def __init__(self) -> None:
                super().__init__([config], {config.model_key: _four_day_classification_frame()})
                self.fail_initial_running_upsert = True

            def upsert_monitor_runtime_state(
                self,
                state: MonitorRuntimeState,
                *,
                expected_owner_run_id: str | None = None,
                expected_owner_revision: int | None = None,
            ) -> None:
                if self.fail_initial_running_upsert and state.last_run_status == "running":
                    self.fail_initial_running_upsert = False
                    raise RuntimeError("warehouse unavailable while marking running state")
                super().upsert_monitor_runtime_state(
                    state,
                    expected_owner_run_id=expected_owner_run_id,
                    expected_owner_revision=expected_owner_revision,
                )

        repo = _InitialRunningUpsertFailureRepo()
        original_backoff = settings.refresh_failure_backoff_minutes
        object.__setattr__(settings, "refresh_failure_backoff_minutes", 0)
        try:
            first_batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

            assert first_batch.failed_models == 1
            assert first_batch.models == 0
            first_result = first_batch.results[0]
            assert first_result.status == "failed"
            assert first_result.run_id is not None
            assert first_result.error == "warehouse unavailable while marking running state"
            # Run row must be marked failed, never left orphaned as 'running'.
            assert repo.runs[first_result.run_id]["status"] == "failed"
            assert repo.has_running_refresh_run(config.model_key) is False
            # Lease must be released so an immediate retry can run.
            assert repo.leases[config.model_key]["owner_run_id"] == ""

            retry_batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
            assert retry_batch.succeeded_models == 1
            assert retry_batch.models == 1
            assert retry_batch.failed_models == 0
            assert len(repo.published_generations) == 1
        finally:
            object.__setattr__(settings, "refresh_failure_backoff_minutes", original_backoff)

    def test_startup_runtime_state_failure_preserves_original_error_when_cleanup_bookkeeping_fails(
        self,
    ) -> None:
        config = _labeled_bootstrap_config("startup_double_fail_model")

        class _StartupBookkeepingFailureRepo(_LeaseBackedRepository):
            def upsert_monitor_runtime_state(
                self,
                state: MonitorRuntimeState,
                *,
                expected_owner_run_id: str | None = None,
                expected_owner_revision: int | None = None,
            ) -> None:
                del expected_owner_run_id, expected_owner_revision
                if state.last_run_status == "running":
                    raise RuntimeError("original running state write error")
                raise RuntimeError("secondary failure runtime state error")

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> bool:
                del run_id, kwargs
                raise RuntimeError("secondary complete_refresh_run error")

            def release_refresh_lease(
                self,
                *,
                model_key: str,
                run_id: str,
                owner_revision: int | None = None,
            ) -> None:
                self.release_calls.append((model_key, run_id, owner_revision))
                raise RuntimeError("secondary lease release error")

        repo = _StartupBookkeepingFailureRepo(
            [config], {config.model_key: _four_day_classification_frame()}
        )

        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.failed_models == 1
        assert batch.results[0].status == "failed"
        assert batch.results[0].run_id is not None
        assert batch.results[0].error == "original running state write error"
        assert len(repo.release_calls) == 1

    def test_start_refresh_run_failure_releases_acquired_lease(self) -> None:
        config = _labeled_bootstrap_config("start_run_fail_model")

        class _FailingStartRunRepo(_LeaseBackedRepository):
            def start_refresh_run(self, **kwargs: object) -> str:
                del kwargs
                raise RuntimeError("refresh_runs insert failed")

        frame = _four_day_classification_frame()
        repo = _FailingStartRunRepo([config], {config.model_key: frame})

        batch = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

        assert batch.failed_models == 1
        assert batch.results[0].run_id is None
        assert batch.results[0].error == "refresh_runs insert failed"
        assert repo.leases[config.model_key]["owner_run_id"] == ""
        assert len(repo.release_calls) == 1


class TestPerModelLeaseOwnershipAndConcurrency:
    def test_concurrent_refresh_same_monitor_excludes_second_worker_with_lease(self) -> None:
        config = _labeled_bootstrap_config("concurrent_leased_model")
        select_barrier = threading.Barrier(2, timeout=5.0)
        loser_finished = threading.Event()

        class _ConcurrentLeaseRepo(_LeaseBackedRepository):
            def has_running_refresh_run(self, model_key: str) -> bool:
                running = super().has_running_refresh_run(model_key)
                select_barrier.wait()
                return running

            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                loser_finished.wait(timeout=5.0)
                return super().load_monitor_frame(*args, **kwargs)

        frame = _four_day_classification_frame()
        repo = _ConcurrentLeaseRepo([config], {config.model_key: frame})

        def _worker() -> RefreshBatchResult:
            try:
                return run_refresh_cycle(
                    repo,  # type: ignore[arg-type]
                    model_key=config.model_key,
                    scope="bootstrap",
                )
            finally:
                loser_finished.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(_worker)
            f2 = executor.submit(_worker)
            batches = [f1.result(timeout=10.0), f2.result(timeout=10.0)]

        assert sum(batch.succeeded_models for batch in batches) == 1
        assert sum(batch.skipped_models for batch in batches) == 1
        assert sum(batch.failed_models for batch in batches) == 0
        assert sum(batch.models for batch in batches) == 1
        assert len(repo.started_run_ids) == 1
        assert len(repo.published_generations) == 1
        assert repo.leases[config.model_key]["owner_run_id"] == ""

    def test_concurrent_refresh_same_monitor_excludes_second_worker_without_lease_api(self) -> None:
        config = _labeled_bootstrap_config("concurrent_in_process_model")
        select_barrier = threading.Barrier(2, timeout=5.0)
        loser_finished = threading.Event()

        class _NoLeaseConcurrentRepo(_RecordingDailyFactRepository):
            def __init__(self) -> None:
                super().__init__(config, _four_day_classification_frame())
                self._lock = threading.Lock()

            def has_running_refresh_run(self, model_key: str) -> bool:
                del model_key
                select_barrier.wait()
                return False

            def start_refresh_run(self, **kwargs: object) -> str:
                with self._lock:
                    return super().start_refresh_run(**kwargs)

            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                loser_finished.wait(timeout=5.0)
                return super().load_monitor_frame(*args, **kwargs)

            def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
                with self._lock:
                    super().complete_refresh_run(run_id, **kwargs)

        repo = _NoLeaseConcurrentRepo()

        def _worker() -> RefreshBatchResult:
            try:
                return run_refresh_cycle(
                    repo,  # type: ignore[arg-type]
                    model_key=config.model_key,
                    scope="bootstrap",
                )
            finally:
                loser_finished.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(_worker)
            f2 = executor.submit(_worker)
            batches = [f1.result(timeout=10.0), f2.result(timeout=10.0)]

        assert sum(batch.succeeded_models for batch in batches) == 1
        assert sum(batch.skipped_models for batch in batches) == 1
        assert sum(batch.failed_models for batch in batches) == 0
        assert len(repo.replaced_results) == 1
        assert len(repo.completed_runs) == 1

    @pytest.mark.parametrize(
        ("scope_a", "model_key_a", "scope_b", "model_key_b"),
        [
            ("bootstrap", "overlap_model", "drift_quality", ""),
            ("performance_repair", "", "bootstrap", "overlap_model"),
        ],
    )
    def test_overlapping_scopes_on_same_monitor_are_mutually_excluded(
        self,
        scope_a: str,
        model_key_a: str,
        scope_b: str,
        model_key_b: str,
    ) -> None:
        config = _labeled_bootstrap_config("overlap_model")
        due_state = MonitorRuntimeState(
            model_key=config.model_key,
            bootstrap_status="completed",
            last_drift_refresh_at="2026-01-03T00:00:00+00:00",
            last_performance_refresh_at="2026-01-03T00:00:00+00:00",
            next_drift_due_at="2026-01-03T06:00:00+00:00",
            next_performance_due_at="2026-01-03T06:00:00+00:00",
        )
        select_barrier = threading.Barrier(2, timeout=5.0)
        loser_finished = threading.Event()

        class _OverlappingScopeRepo(_LeaseBackedRepository):
            def has_running_refresh_run(self, model_key: str) -> bool:
                running = super().has_running_refresh_run(model_key)
                select_barrier.wait()
                return running

            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                loser_finished.wait(timeout=5.0)
                return super().load_monitor_frame(*args, **kwargs)

        repo = _OverlappingScopeRepo(
            [config],
            {config.model_key: _four_day_classification_frame()},
            runtime_states={config.model_key: due_state},
        )

        def _worker(scope_name: str, key: str) -> RefreshBatchResult:
            try:
                return run_refresh_cycle(
                    repo,  # type: ignore[arg-type]
                    model_key=key,
                    scope=scope_name,  # type: ignore[arg-type]
                )
            finally:
                loser_finished.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(_worker, scope_a, model_key_a)
            f2 = executor.submit(_worker, scope_b, model_key_b)
            batches = [f1.result(timeout=10.0), f2.result(timeout=10.0)]

        assert sum(batch.succeeded_models for batch in batches) == 1
        assert sum(batch.skipped_models for batch in batches) == 1
        assert sum(batch.failed_models for batch in batches) == 0
        assert len(repo.published_generations) == 1

    def test_concurrent_refresh_different_monitors_run_in_parallel(self) -> None:
        config_a = _labeled_bootstrap_config("parallel_model_a")
        config_b = _labeled_bootstrap_config("parallel_model_b")
        frame = _four_day_classification_frame()
        parallel_barrier = threading.Barrier(2, timeout=5.0)

        class _ParallelDifferentModelsRepo(_LeaseBackedRepository):
            def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                parallel_barrier.wait()
                return super().load_monitor_frame(*args, **kwargs)

        repo = _ParallelDifferentModelsRepo(
            [config_a, config_b],
            {config_a.model_key: frame, config_b.model_key: frame},
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_a = executor.submit(
                run_refresh_cycle,
                repo,  # type: ignore[arg-type]
                model_key=config_a.model_key,
                scope="bootstrap",
            )
            f_b = executor.submit(
                run_refresh_cycle,
                repo,  # type: ignore[arg-type]
                model_key=config_b.model_key,
                scope="bootstrap",
            )
            batch_a = f_a.result(timeout=10.0)
            batch_b = f_b.result(timeout=10.0)

        assert batch_a.succeeded_models == 1
        assert batch_b.succeeded_models == 1
        assert {key for key, _ in repo.published_generations} == {
            "parallel_model_a",
            "parallel_model_b",
        }

    @pytest.mark.parametrize("expire_stage", ["before_persistence", "before_publish"])
    def test_expired_lease_takeover_fences_older_worker(
        self, monkeypatch, expire_stage: str
    ) -> None:
        config = _labeled_bootstrap_config("fenced_model")
        clock = {"now": pd.Timestamp("2026-01-20T12:00:00+00:00")}
        monkeypatch.setattr(refresh_runner_module, "_utc_now", lambda: clock["now"])
        original_stale = settings.refresh_stale_run_minutes
        object.__setattr__(settings, "refresh_stale_run_minutes", 5)

        try:
            takeover_done = {"done": False}
            worker2_batch_box: list[RefreshBatchResult] = []

            class _ExpiredTakeoverRepo(_LeaseBackedRepository):
                def _trigger_worker2_takeover(self) -> None:
                    if takeover_done["done"]:
                        return
                    takeover_done["done"] = True
                    # Advance past Worker 1's 5-minute lease and run Worker 2 cleanly.
                    clock["now"] = pd.Timestamp("2026-01-20T12:10:00+00:00")
                    worker2_batch = run_refresh_cycle(
                        self,  # type: ignore[arg-type]
                        model_key=config.model_key,
                        scope="bootstrap",
                    )
                    worker2_batch_box.append(worker2_batch)

                def has_running_refresh_run(self, model_key: str) -> bool:
                    # Allow Worker 2 to enter _execute_target after Worker 1's lease expired.
                    if takeover_done["done"]:
                        return False
                    return super().has_running_refresh_run(model_key)

                def load_monitor_frame(self, *args, **kwargs) -> pd.DataFrame:
                    frame = super().load_monitor_frame(*args, **kwargs)
                    if expire_stage == "before_persistence":
                        self._trigger_worker2_takeover()
                    return frame

                def replace_all_refresh_results(
                    self,
                    model_key: str,
                    result: RefreshResult,
                    source_run_id: str | None = None,
                ) -> None:
                    super().replace_all_refresh_results(
                        model_key, result, source_run_id=source_run_id
                    )
                    if expire_stage == "before_publish":
                        self._trigger_worker2_takeover()

            repo = _ExpiredTakeoverRepo(
                [config], {config.model_key: _four_day_classification_frame()}
            )
            worker1_batch = run_refresh_cycle(
                repo,  # type: ignore[arg-type]
                model_key=config.model_key,
                scope="bootstrap",
            )

            assert len(worker2_batch_box) == 1
            worker2_batch = worker2_batch_box[0]
            assert worker2_batch.succeeded_models == 1
            assert worker2_batch.models == 1

            # Worker 1 was fenced out and failed cleanly without publishing or pruning.
            assert worker1_batch.failed_models == 1
            assert worker1_batch.models == 0
            worker1_run_id = worker1_batch.results[0].run_id
            worker2_run_id = worker2_batch.results[0].run_id
            assert worker1_run_id is not None
            assert worker2_run_id is not None
            assert worker1_run_id != worker2_run_id

            assert repo.runs[worker1_run_id]["status"] == "failed"
            assert repo.runs[worker2_run_id]["status"] == "completed"
            # Only Worker 2 published and pruned.
            assert repo.published_generations == [(config.model_key, worker2_run_id)]
            assert len(repo.prune_calls) == 1
            if expire_stage == "before_persistence":
                # Worker 1 never even wrote staged rows.
                assert repo.replaced_calls == [(config.model_key, worker2_run_id)]
            # Worker 2's completed runtime state was NOT clobbered by Worker 1.
            final_state = repo.runtime_states[config.model_key]
            assert final_state.bootstrap_status == "completed"
            assert final_state.last_run_status == "completed"
            assert final_state.consecutive_failures == 0
            assert repo.leases[config.model_key]["owner_revision"] == 3
        finally:
            object.__setattr__(settings, "refresh_stale_run_minutes", original_stale)
